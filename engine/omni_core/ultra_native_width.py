"""Atomic growth-only native26 width/head geometry over original owners.

The private candidate or exact Complete constructor owns topology custody.
Every packed projection, control, view, accepted activity and chronological
record is staged before one callback-free publication. Original learned IDs
are not replaced, birth descriptors are never resealed, and cleanup retains
explicit committed fate rather than replaying a successful mutation.
"""
from __future__ import annotations

from contextlib import ExitStack
import threading

import torch

from . import ultra_geometry_journal as journal
from . import ultra_native_neural_state as neural
from .ultra_native_factory import UltraRegistryDomain
from .ultra_native_checkpoint import _SWAP_FIELDS
from .ultra_native_router_geometry import _locked, _resident_memory_fence
from .ultra_projection_coordinates import prepare_projection_coordinates
from .ultra_projection_geometry import _Retirement, _cancel
from .ultra_torch_cortex import UltraCorticalControlOwner, CORTICAL_ROLES, CONTROL_NAMES
from .ultra_width_activity import WidthActivityStage, WidthActivityGroup


class UltraNativeWidthError(ValueError): pass


_SOURCE_KEY = object()


class _GeometrySourceFence:
    """Actual already-held capabilities, never a serialized pre-fenced flag."""
    def __init__(self, key, closure, capabilities, memory_group, memory_capability):
        if key is not _SOURCE_KEY: raise UltraNativeWidthError("geometry source custody is internal to the actual collective writer")
        self.key, self.closure, self.capabilities = key, closure, dict(capabilities)
        self.memory_group, self.memory_capability = memory_group, memory_capability
        self.thread = threading.get_ident()

    def require(self, domain, projections):
        if self.key is not _SOURCE_KEY or self.thread != threading.get_ident() or domain not in self.closure.domains:
            raise UltraNativeWidthError("geometry source custody is foreign or expired")
        for owner in domain.lifetime.owners:
            owner._require_capability(self.capabilities.get(id(owner)))
        for owner in domain.lifetime.cortical_owners:
            if (owner._mutation_phase is None or getattr(owner, "_learned_capability", None) is not self.capabilities.get(id(owner))):
                raise UltraNativeWidthError("geometry source lost its actual cortical learned fence")
        for owner in domain.lifetime.recurrence_owners:
            if not owner._busy or getattr(owner, "_learned_capability", None) is not self.capabilities.get(id(owner)):
                raise UltraNativeWidthError("geometry source lost its actual recurrence fence")
        for owner in domain.lifetime.substrate_owners:
            if owner._paged_authority is not None:
                if self.memory_group is None: raise UltraNativeWidthError("geometry source lost its paged memory fence")
                self.memory_group._require_fence(self.memory_capability, owner)
            elif not owner._busy or owner._parameter_capability is None or not owner._activity()._busy:
                raise UltraNativeWidthError("geometry source lost its resident learned/activity fence")
        families = (*domain.lifetime.recurrence_owners, *domain.lifetime.substrate_owners, *domain.lifetime.cortical_owners)
        return (tuple(neural._projection_signature(owner) for owner in projections), tuple(families),
            tuple(owner.generation_signature() for owner in families))


class _GeometryRetirement:
    def __init__(self, values, payload=None): self.retirement, self.payload = _Retirement(values), payload
    def release(self):
        self.retirement.close(); self.payload = None


def _target(domain, root):
    paths = tuple(path for path, module in domain.root.named_modules(remove_duplicate=False)
        if module is getattr(root, "decoder", root))
    if not paths: raise UltraNativeWidthError("native width target has no exact owned construction path")
    # Aliases share the same canonical object/ID. Construction replay already
    # uses the first actual named path, not a requirement to erase aliases.
    return paths[0]


def _source(domain):
    return (domain._mutation_revision, domain._current()[1], id(domain.generator),
        domain.generator.get_state().numpy().tobytes(), journal.history_signature(domain._geometry_history))


def _plan_source(plan):
    # Frozen records contain mutable dictionaries and are not by themselves
    # source custody across allocation callbacks. Keep primitive local values.
    return (id(plan), id(plan.root), journal.canonical(plan.public()),
        tuple((id(owner), name, before, after) for owner, name, before, after in plan.attributes),
        tuple((path, id(module), width) for path, module, width in plan.rotary),
        tuple((id(region), width) for region, width in plan.cortical))


def _apply_owned_width(brain, domain_plans, *, roots, parent_axes=None, replay_records=None, activity=True, cancelled=None,
        _connected=None, parent_coordinates=None):
    """Internal only: requires actual non-nested exclusive topology writers."""
    domain_plans, parent_axes, replay_records = tuple(domain_plans), parent_axes or {}, replay_records or {}
    parent_coordinates = parent_coordinates or {}
    if _connected is not None:
        from .ultra_connected_width import ConnectedWidthPlan
        if (type(_connected) is not ConnectedWidthPlan or _connected.brain is not brain or not activity
                or len(domain_plans) != len(_connected.domain_plans)
                or any(domain is not original or plan is not expected
                    for (domain, plan), (original, expected) in zip(domain_plans, _connected.domain_plans))
                or parent_axes != _connected.parent_axes or parent_coordinates != _connected.parent_coordinates):
            raise UltraNativeWidthError("connected width needs its exact actual all-component plan, not a caller flag")
    if not domain_plans or len({id(domain) for domain, _plan in domain_plans}) != len(domain_plans):
        raise UltraNativeWidthError("native width publication needs distinct exact local domains")
    for domain, plan in domain_plans:
        if (type(domain) is not UltraRegistryDomain or domain._boundary_thread != threading.get_ident()
                or not domain._execution_gate.owns("topology") or domain._execution_gate._writer_stack != ["topology"]
                or plan.root is not domain.root):
            raise UltraNativeWidthError("native width publication lacks its genuine original-domain topology writer")
    root, _modules = neural._roots(tuple(roots))
    closure = neural._inspect(root)
    if any(domain not in closure.domains for domain, _plan in domain_plans):
        raise UltraNativeWidthError("native width publication omitted its complete actual neural roots")
    memories = tuple({id(owner): owner for source in closure.domains for owner in source.lifetime.substrate_owners}.values())
    memory_group = None
    paged_memories = tuple(owner for owner in memories if owner._paged_authority is not None)
    if paged_memories:
        from .ultra_substrate_mutation_group import UltraMemoryMutationGroup
        memory_group = UltraMemoryMutationGroup(paged_memories, ".")
    tickets, stages, registry_leases, retained_sizes, retired, activity_stage = {}, [], {}, {}, [], None
    committed, changes = False, []
    reserve, lease = 0, None
    first = domain_plans[0][0]
    with ExitStack() as scopes:
        scopes.enter_context(_locked(closure, memories))
        # Queued old schedule payloads retire through their original control
        # owner. Drain only after the actual mutation phases unwind, while the
        # original sorted locks/topology custody still remain held.
        def drain(controls):
            with controls._phase("native-width-retirement", allow_pending=True): controls._cleanup(committed=committed)
        for controls in closure.cortical: scopes.callback(drain, controls)
        capabilities = scopes.enter_context(neural._fenced(closure))
        memory_capability = None if memory_group is None else scopes.enter_context(memory_group.fence("native-width-geometry"))
        for owner in memories:
            if owner._paged_authority is None: scopes.enter_context(_resident_memory_fence(owner))
        for domain, _plan in domain_plans:
            if domain._device_adapter is not None: scopes.enter_context(domain._device_adapter.domain_activity())
        before = neural._signature(closure)
        sources = {id(domain): _source(domain) for domain, _plan in domain_plans}
        memory_before = tuple(owner.generation_signature() for owner in memories)
        source_fence = _GeometrySourceFence(_SOURCE_KEY, closure, capabilities, memory_group, memory_capability)
        plans_before = tuple(_plan_source(plan) for _domain, plan in domain_plans)
        hosts_before = tuple(id(getattr(brain, name, None)) for name in ("decoder", "config", "router"))
        connected_before = None if _connected is None else _connected.plan_source_signature()
        sql_boundaries = []
        sql_sources = ()
        try:
            if _connected is not None: _connected.fence(brain, closure, source_fence, scopes=scopes)
            if activity:
                last = domain_plans[-1][1]
                a, b = parent_axes.get(id(domain_plans[-1][0]), ((), ()))
                segments = ()
                if a:
                    _maps, segments = journal.parent_axis_embeddings(tuple(a), tuple(b),
                        parent_coordinates.get(id(domain_plans[-1][0]), ()))
                else: segments = ((0, 0, last.before["d_model"]),)
                axes = {region: (plan.before["d_model"], width, ((0, 0, plan.before["d_model"]),))
                    for _domain, plan in domain_plans for region, width in plan.cortical}
                if _connected is not None:
                    activity_stage = WidthActivityGroup(_connected.activity_hosts(), axes, scopes=scopes,
                        field_axes=_connected.activity_field_axes())
                    sql_sources = _connected.sql_sources()
                else:
                    activity_stage = WidthActivityStage.__new__(WidthActivityStage)
                    activity_stage.fence(brain, axes, (last.before["d_model"], last.after["d_model"], tuple(segments), first.resources), scopes=scopes)
                    sql_sources = tuple((brain, name, getattr(brain, name), domain_plans[-1][0])
                        for name in ("replay", "paged_working_memory") if getattr(brain, name, None) is not None)
                from .ultra_sqlite_state import SqliteSourceCohort
                fenced_sql = sql_sources if _connected is None else _connected.sql_sources(include_unchanged=True)
                if len({id(owner) for _host, _name, owner, _domain in fenced_sql}) != len(fenced_sql):
                    raise UltraNativeWidthError("connected historical rows cannot alias different canonical host axes")
                cohort = SqliteSourceCohort(tuple((owner, "replay" if name == "replay" else "working")
                    for _host, name, owner, _domain in fenced_sql), resources=first.resources)
                def close_sql_source():
                    try: cohort.close()
                    except BaseException as error:
                        error.committed = committed
                        error.operation = "native-width-SQL-source-retirement"
                        raise
                scopes.callback(close_sql_source)
                sql_boundaries.extend(cohort.enter())
            for domain, _plan in sorted(domain_plans, key=lambda item: id(item[0])):
                tickets[id(domain)] = scopes.enter_context(domain.stage(_geometry_fence=source_fence))
            reserve = 262144 + sum(len(plan.projections) * 2048 for _domain, plan in domain_plans)
            lease = first.resources.acquire(reserve, "Ultra atomic native width source and bounded staging metadata")
            def change(target, key, value): changes.append((target, key, key in target, target.get(key), value))
            records, region_axes = [], {}
            for domain, plan in domain_plans:
                ticket = tickets[id(domain)]
                replay = replay_records.get(id(domain))
                if replay is not None:
                    journal.validate_width(replay)
                    ticket.generator.set_state(torch.frombuffer(bytearray(replay.rng_before), dtype=torch.uint8))
                rng_before = ticket.generator.get_state().numpy().tobytes()
                for item in plan.projections:
                    if not item.changed: continue
                    if item.owner._epoch >= (1 << 63) - 1:
                        raise UltraNativeWidthError("native width projection epoch is exhausted")
                    candidate, proof = prepare_projection_coordinates(item.owner, *item.after,
                        row_segments=item.row_segments, column_segments=item.column_segments,
                        capability=capabilities[id(item.owner)], generator=ticket.generator,
                        initial_level=item.initial_level, zero_new_rows=item.zero_new_rows, cancelled=cancelled)
                    stages.append(candidate)
                    if proof["unmappedParentLogicalContacts"] or proof["unmappedParentParallelContacts"]:
                        raise UltraNativeWidthError("native width staging did not retain every original learned contact")
                    fields = _SWAP_FIELDS + (("_credit_binding", "_bias_credit_binding", "_activity_dirty_page_limit")
                        if item.owner._paged_activity_state else ())
                    for field in fields:
                        change(item.owner.__dict__, field, candidate.__dict__[field])
                        change(candidate.__dict__, field, item.owner.__dict__[field])
                    change(item.owner.__dict__, "_epoch", item.owner._epoch + 1)
                for region, width in plan.cortical:
                    original = region.control_owner
                    if original._epoch >= (1 << 63) - 1 or original.revision >= (1 << 63) - 1:
                        raise UltraNativeWidthError("native width cortical revision is exhausted")
                    candidate = UltraCorticalControlOwner(original.owner_id, width, resources=original.resources,
                        seed=original.seed, learning_rate=original.learning_rate)
                    stages.append(candidate)
                    for role in CORTICAL_ROLES:
                        for name in CONTROL_NAMES:
                            candidate.codes[role][name][:original.width] = original.codes[role][name]
                            candidate.remainders[role][name][:original.width] = original.remainders[role][name]
                    candidate.revision = original.revision + 1
                    for field in (*neural._CORTICAL_FIELDS, "width"):
                        change(original.__dict__, field, candidate.__dict__[field])
                        change(candidate.__dict__, field, original.__dict__[field])
                    change(original.__dict__, "_epoch", original._epoch + 1)
                    change(region.__dict__, "width", width)
                    region_axes[region] = (plan.before["d_model"], width, ((0, 0, plan.before["d_model"]),))
                for path, rotary, width in plan.rotary:
                    size = 8192 + width * 8
                    rotary_lease = domain.resources.acquire(size, "Ultra actual attention rotary geometry")
                    # Own the new computed (not learned) cache with the actual
                    # lifetime. Existing cache rows are disposable, not context.
                    registry_leases.setdefault(id(domain), []).append(rotary_lease)
                    retained_sizes[id(domain)] = retained_sizes.get(id(domain), 0) + size
                    inverse = 1. / (rotary.base ** (torch.arange(0, width, 2, dtype=torch.float32,
                        device=rotary.inverse_frequency.device) / float(width)))
                    buffers = dict(rotary._buffers)
                    buffers.update(inverse_frequency=inverse, cos=torch.empty((0, inverse.numel()),
                        dtype=rotary.cos.dtype, device=rotary.cos.device), sin=torch.empty((0, inverse.numel()),
                        dtype=rotary.sin.dtype, device=rotary.sin.device))
                    change(rotary.__dict__, "_buffers", buffers); change(rotary.__dict__, "head_dim", width)
                for target, name, old, new in plan.attributes:
                    if getattr(target, name) != old: raise UltraNativeWidthError("native width source view changed during staging")
                    change(target.__dict__, name, new)
                parents_before, parents_after = parent_axes.get(id(domain), ((), ()))
                scope = "bridge" if parents_before else "single"
                if scope == "bridge":
                    actual_brain = brain if _connected is None else _connected.host_for(domain)
                    for name in journal.GEOMETRY_FIELDS:
                        if getattr(actual_brain.config, name) != plan.before[name]:
                            raise UltraNativeWidthError("bridge configuration differs from its actual pre-publication geometry")
                        change(actual_brain.config.__dict__, name, plan.after[name])
                parent_segments = parent_coordinates.get(id(domain), ())
                if scope == "bridge":
                    _maps, segments = journal.parent_axis_embeddings(tuple(parents_before), tuple(parents_after), parent_segments)
                else: segments = ((0, 0, plan.before["d_model"]),)
                record = journal.WidthRecord(sum(event.kind == "width" for event in domain._geometry_history),
                    scope, _target(domain, plan.root) if scope == "single" else "",
                    journal.geometry(plan.before, scope=scope), journal.geometry(plan.after, scope=scope),
                    tuple(parents_before), tuple(parents_after), tuple(segments), journal.digest(plan.public()),
                    rng_before, ticket.generator.get_state().numpy().tobytes(), parent_segments)
                journal.validate_width(record)
                if replay is not None and journal.encode_width(record) != journal.encode_width(replay):
                    raise UltraNativeWidthError("native width constructor replay differs from its exact recorded plan/private RNG")
                history = journal.append_event(domain, "width", record, plan.before["d_model"])
                registry_size = domain._registry_bytes + 32768 + journal.history_reserve(history)
                registry = domain.resources.acquire(registry_size, "Ultra native width registry and immutable chronological journal")
                registry_leases.setdefault(id(domain), []).append(registry)
                change(domain.__dict__, "generator", ticket.generator)
                change(domain.__dict__, "_geometry_history", history)
                change(domain.__dict__, "_registry_lease", registry)
                change(domain.__dict__, "_registry_bytes", registry_size)
                change(domain.__dict__, "_mutation_revision", domain._mutation_revision + 1)
                if domain._registry_lease is not None: retired.append(domain._registry_lease)
                retained = tuple(registry_leases[id(domain)][:-1])
                if retained:
                    change(domain.lifetime.__dict__, "_buffer_leases", domain.lifetime._buffer_leases + retained)
                    change(domain.lifetime.__dict__, "_auxiliary_bytes", domain.lifetime._auxiliary_bytes + retained_sizes[id(domain)])
                records.append(record)
            if activity:
                plan = domain_plans[-1][1]
                record = records[-1]
                activity_stage.prepare()
                changes.extend(activity_stage.changes)
                retention = (activity_stage.host_retention if type(activity_stage) is WidthActivityGroup else
                    ((domain_plans[-1][0], getattr(activity_stage, "host_leases", ()), getattr(activity_stage, "host_bytes", 0)),))
                for retained_domain, host_leases, host_bytes in retention:
                    if not host_leases: continue
                    parent = retained_domain.lifetime
                    # Include earlier computed rotary leases on this same key.
                    value = next((value for target, key, _exists, _old, value in reversed(changes)
                        if target is parent.__dict__ and key == "_buffer_leases"), parent._buffer_leases)
                    change(parent.__dict__, "_buffer_leases", value + host_leases)
                    size = sum(int(getattr(value, "size", 0)) for value in host_leases)
                    # Lease implementations do not expose a uniform byte field;
                    # the stage records its actual pre-admitted payload total.
                    size = host_bytes
                    previous = next((value for target, key, _exists, _old, value in reversed(changes)
                        if target is parent.__dict__ and key == "_auxiliary_bytes"), parent._auxiliary_bytes)
                    change(parent.__dict__, "_auxiliary_bytes", previous + size)
                from .ultra_history_geometry import issue_history_geometry, ATTRIBUTE
                for _host, _name, owner, domain in sql_sources:
                    future = next(value for target, key, _exists, _old, value in changes
                        if target is domain.__dict__ and key == "_geometry_history")
                    mapper = issue_history_geometry(owner, tuple(event.record for event in future if event.kind == "width"), first.resources)
                    stages.append(mapper)
                    change(owner.__dict__, ATTRIBUTE, mapper)
                    parent = domain.lifetime
                    previous = next((value for target, key, _exists, _old, value in reversed(changes)
                        if target is parent.__dict__ and key == "_metadata_leases"), parent._metadata_leases)
                    change(parent.__dict__, "_metadata_leases", previous + (mapper,))
                    previous_size = next((value for target, key, _exists, _old, value in reversed(changes)
                        if target is parent.__dict__ and key == "_metadata_bytes"), parent._metadata_bytes)
                    change(parent.__dict__, "_metadata_bytes", previous_size + mapper.required_bytes)
            if _connected is not None: _connected.prepare(changes)
            _cancel(cancelled)
            if (tuple(_plan_source(plan) for _domain, plan in domain_plans) != plans_before
                    or tuple(id(getattr(brain, name, None)) for name in ("decoder", "config", "router")) != hosts_before
                    or _connected is not None and _connected.plan_source_signature() != connected_before):
                raise UltraNativeWidthError("native coordinate plan or canonical host changed during width admission")
            if (neural._signature(closure) != before or tuple(owner.generation_signature() for owner in memories) != memory_before
                    or any(_source(domain) != sources[id(domain)] for domain, _plan in domain_plans)):
                raise UltraNativeWidthError("native learned/source geometry changed during atomic width staging")
            if activity_stage is not None: activity_stage.validate()
            if _connected is not None: _connected.validate()
            for boundary in sql_boundaries: boundary.validate()
            try:
                for target, key, _exists, _old, value in changes: target[key] = value
            except BaseException:
                for target, key, exists, old, _value in reversed(changes):
                    if exists: target[key] = old
                    else: target.pop(key, None)
                raise
            committed = True
            for ticket in tickets.values(): ticket.committed = True
            if activity_stage is not None:
                activity_stage.committed = True
                retired.extend(activity_stage.retired)
            if _connected is not None: retired.extend(_connected.retired)
            return {"geometryChanged": True, "ownerIdentitiesPreserved": True, "birthDescriptorPreserved": True,
                "acceptedActivityPreserved": bool(activity), "functionPreserved": False,
                "requiresActualTrainingAndEvaluation": True, "constructionRecords": [journal.encode_width(record) for record in records]}
        except BaseException as error:
            pending = getattr(error, "retirement_owner", None)
            if type(pending) is _Retirement: stages.append(pending)
            raise
        finally:
            from .ultra_history_geometry import UltraHistoryGeometry
            pending = [value for value in stages if not committed or type(value) is not UltraHistoryGeometry]
            if not committed:
                pending.extend(value for values in registry_leases.values() for value in values)
                if activity_stage is not None: pending.extend(activity_stage.staged)
                if _connected is not None: pending.extend(_connected.staged)
            else: pending.extend(retired)
            if lease is not None: pending.append(lease)
            if pending: first._retired.append((_GeometryRetirement(pending, changes), changes, reserve))
            first._cleanup(committed=committed)


def grow_private_width(custody, mutation, *, cancelled=None):
    """Private-source width/head authoring; never a live/UI config overwrite."""
    from .ultra_evolution_custody import UltraEvolutionPrivateStage
    from .ultra_connected_host import UltraConnectedBrainHost
    from .ultra_evolution_random import actual_native_host
    from .architecture_migration import assert_architecture_quiescent, geometry_candidate_config, normalize_architecture_change
    if type(custody) is not UltraEvolutionPrivateStage:
        raise UltraNativeWidthError("native width growth requires issued private Complete candidate custody")
    if type(mutation) is not dict:
        raise UltraNativeWidthError("private width growth requires its exact typed mutation")
    change = normalize_architecture_change({key: value for key, value in mutation.items() if key != "compatibilityBoundary"})
    if change is None or change["mutation"] not in ("resize-width", "repartition-heads"):
        raise UltraNativeWidthError("private width authoring supports only explicit width/head mutations")
    brain = custody.brain
    try:
        host = actual_native_host(brain)
    except (AttributeError, ValueError) as error:
        raise UltraNativeWidthError("private width lost its exact open native host/policy") from error
    if host is None or host.resources.policy is not custody.policy:
        raise UltraNativeWidthError("private width lost its exact open native host/policy")
    assert_architecture_quiescent(brain)
    connected = type(host) is UltraConnectedBrainHost
    path = change.get("regionPath")
    if connected:
        from .ultra_connected_width import connected_width_leaf, plan_connected_width
        if path is None: raise UltraNativeWidthError("connected Ultra width needs its exact qualified regionPath")
        target = connected_width_leaf(brain, path)
    else:
        if path is not None: raise UltraNativeWidthError("single Ultra width must omit regionPath")
        target = brain
    before = {name: getattr(target.config, name) for name in journal.GEOMETRY_FIELDS}
    after = geometry_candidate_config(before, {key: value for key, value in change.items() if key != "regionPath"})
    after = {name: after[name] for name in journal.GEOMETRY_FIELDS}
    roots = tuple(brain._trainable_modules())
    if connected:
        plan = plan_connected_width(brain, path, after)
        boundary = host.result.domain
    else:
        from .ultra_native_width_layout import plan_single_width
        plan = plan_single_width(host.result.module, after)
        boundary = host.result.registry_domain
    custody.begin_mutation()
    with boundary.quiescent_growth(cancelled=cancelled):
        receipt = (_apply_owned_width(brain, plan.domain_plans, roots=roots, parent_axes=plan.parent_axes,
            parent_coordinates=plan.parent_coordinates, _connected=plan, cancelled=cancelled) if connected else
            _apply_owned_width(brain, ((boundary, plan),), roots=roots, cancelled=cancelled))
    custody.validate()
    brain.core_pager.refresh_budget(force=True)
    return {**receipt, "regionPath": list(path) if path is not None else None,
        "actualTargetGeometryBefore": before, "actualTargetGeometryAfter": after}


__all__ = ["UltraNativeWidthError", "_apply_owned_width", "grow_private_width"]
