"""Qualified addresses over real, independently owned native parent domains.

Qualification never rewrites an original learned owner/contact/cursor ID.
Two divergent descendants can retain the same native namespace while living
under distinct connected region addresses. Identical complete states may be
deduplicated only by the verified parent staging caller, never by ancestry.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import json
import threading

from torch import nn

from .ultra_native_factory import UltraNativeFactoryResult, UltraRegistryDomain
from .ultra_native_runtime import REGISTRY_ATTRIBUTE, DOMAIN_ATTRIBUTE, RECURRENCE_ATTRIBUTE, CORTICAL_ATTRIBUTE


FORMAT = "omni-ultra-connected-ownership"
VERSION = 2
COMPOSITE_ATTRIBUTE = "_ultra_native_composite_domain"
SUBSTRATE_ATTRIBUTE = "_ultra_native_substrate_registry"


def _identifier(value):
    if type(value) is not str or not value or len(value.encode()) > 4096 or "\0" in value:
        raise ValueError("connected native address needs a bounded original identity")
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha(value):
    if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("connected native component requires its verified exact complete-state digest")
    return value


@dataclass(frozen=True)
class UltraConnectedComponent:
    """Transferred PRIVATE restored/fresh lifetime, not a live source brain.

    The complete parent loader owns proof that a restored lifetime is isolated
    from its immutable source and supplies its full-state/runtime digests. This
    class validates the real native ownership closure; it does not load a brain,
    invoke saved callables, infer equality from ancestry or clone a float model.
    """
    region_id: str
    parent_ids: tuple[str, ...]
    result: UltraNativeFactoryResult
    complete_sha256: str
    runtime_sha256: str

    def __post_init__(self):
        _identifier(self.region_id); _sha(self.complete_sha256); _sha(self.runtime_sha256)
        if (type(self.parent_ids) is not tuple or not self.parent_ids or
                len(set(self.parent_ids)) != len(self.parent_ids)):
            raise ValueError("connected component must retain every distinct historical parent alias")
        for value in self.parent_ids: _identifier(value)
        from .ultra_connected_native import UltraNativeConnectedForest
        if (type(self.result) not in (UltraNativeFactoryResult, UltraNativeConnectedForest) or
                self.result._closed or self.result._closing or
                type(self.result.registry_domain) not in (UltraRegistryDomain, UltraCompositeDomain)):
            raise ValueError("connected component requires its exact open private native lifetime")

    @property
    def root(self): return self.result.module

    @property
    def domain(self): return self.result.registry_domain


class UltraCompositeDomain:
    """One composite authority over all preserved domains plus fresh bridges.

    Component execution leases are genuine existing domain leases. This
    object owns only operational registry/address metadata, not a second set
    of weights and not a fake single-domain lifetime or caller quiescence bit.
    """
    def __init__(self, root, components, *, resources, bridge_region_id):
        if not isinstance(root, nn.Module): raise TypeError("connected authority needs the actual composed module root")
        components = tuple(components)
        if (not components or any(type(value) is not UltraConnectedComponent for value in components) or
                len({value.region_id for value in components}) != len(components) or
                len({id(value.result) for value in components}) != len(components)):
            raise ValueError("connected authority needs distinct exact component lifetimes/addresses")
        if bridge_region_id not in {value.region_id for value in components}:
            raise ValueError("connected authority lost its genuine new bridge/RNG component")
        all_nodes = {}
        for component in components:
            for module in component.root.modules():
                previous = all_nodes.setdefault(id(module), component.region_id)
                if previous != component.region_id:
                    raise ValueError("independent connected parents cannot share mutable runtime objects")
        self.root, self.components, self.resources = root, components, resources
        self.bridge_region_id = bridge_region_id
        self._lock, self._phase, self._closed = threading.RLock(), None, False
        self._lease, self._retired, self._registry_revision = None, [], 0
        self._cleanup_committed = False
        self._addresses, self._regions, self._activities, self._component_nodes, self._views = {}, {}, {}, all_nodes, {}
        self._view_guards = ()
        size = 32768 + len(tuple(root.modules())) * 1024 + sum(len(value.result.owners) * 512 for value in components)
        with self._transition("construct"):
            self._lease = resources.acquire(size, "Ultra qualified connected owner/domain registry")
            try:
                self._rebuild()
            except BaseException:
                self._retired.append(self._lease); self._lease = None
                self._cleanup()
                raise

    @contextmanager
    def _transition(self, phase):
        with self._lock:
            if self._closed or self._phase is not None:
                raise RuntimeError("connected native authority is closed or reentered during publication")
            self._phase = phase
            try: yield
            finally: self._phase = None

    @property
    def domains(self):
        actual = {}
        for component in self.components:
            values = component.domain.domains if type(component.domain) is UltraCompositeDomain else (component.domain,)
            actual.update((id(value), value) for value in values)
        return tuple(sorted(actual.values(), key=id))

    @property
    def generator(self):
        return next(value.domain.generator for value in self.components if value.region_id == self.bridge_region_id)

    @property
    def mutation_revision(self):
        # An operational CAS stamp, not a replacement for each component's
        # independently retained topology revision and private RNG frontier.
        return self._registry_revision

    def _families(self, component):
        result = component.result
        return (result.owners, result.recurrence_owners, result.cortical_owners, result.substrate_owners)

    @contextmanager
    def _admission_fences(self, *, _memory_group=None, _memory_capability=None):
        from .ultra_torch import UltraTorchMatrixOwner
        from .ultra_torch_cortex import UltraCorticalControlOwner
        from .ultra_substrate import UltraNeuralSubstrate
        families = [dict() for _ in range(4)]
        for component in self.components:
            for values, target in zip(self._families(component), families):
                target.update((id(owner), owner) for owner in values)
        if _memory_group is not None:
            from .ultra_substrate_mutation_group import UltraMemoryMutationGroup
            if (type(_memory_group) is not UltraMemoryMutationGroup
                    or set(families[3]) != {id(owner) for owner in _memory_group.memories}):
                raise ValueError("connected admission requires the exact complete native memory fence")
            _memory_group._require_fence(_memory_capability)
        elif _memory_capability is not None:
            raise ValueError("connected memory admission cannot use an unowned capability")
        # The same family/identity lock order as complete learned snapshots.
        ordered = (*sorted((*families[0].values(), *families[1].values()), key=lambda value: (value.owner_id, id(value))),
            *sorted(families[2].values(), key=lambda value: (value.owner_id, id(value))),
            *sorted(families[3].values(), key=lambda value: (value.owner_id, id(value))))
        with ExitStack() as phases:
            for owner in ordered: phases.enter_context(owner._lock)
            for owner in ordered:
                if type(owner) is UltraTorchMatrixOwner:
                    phases.enter_context(owner._mutation("connected-topology-metadata-admission"))
                elif type(owner) is UltraCorticalControlOwner:
                    phases.enter_context(owner._phase("connected-topology-metadata-admission"))
                elif type(owner) is UltraNeuralSubstrate and _memory_group is not None:
                    _memory_group._require_fence(_memory_capability, owner)
                else:
                    phases.enter_context(owner._learned_phase())
            yield

    def _rebuild(self):
        from .ultra_torch import UltraTorchMatrixOwner
        from .ultra_spiking import UltraSTDPSynapses
        from .ultra_torch_cortex import UltraCorticalControlOwner
        addresses, regions, activities, original_nodes = {}, {}, {}, {}
        for component in self.components:
            component.domain._current()
            nested = component.domain if type(component.domain) is UltraCompositeDomain else None
            def region_path(original):
                return (component.region_id if nested is None else
                    json.dumps((component.region_id, original), separators=(",", ":")))
            for family in self._families(component):
                for owner in family:
                    if id(owner) in addresses: raise ValueError("connected components bill a shared authority twice")
                    prior = None if nested is None else nested.qualified_address(owner)[0]
                    addresses[id(owner)] = (region_path(prior), owner.owner_id)
            for region in component.result.cortical_regions:
                prior = None if nested is None else nested.qualified_address(region.control_owner)[0]
                regions[id(region)] = json.dumps((region_path(prior), region.owner_id), separators=(",", ":"))
            for module in component.root.modules():
                previous = original_nodes.setdefault(id(module), component.region_id)
                if previous != component.region_id: raise ValueError("connected private lifetime aliases another parent")
                key = module.__dict__.get("_ultra_native_activity_key")
                if key is not None:
                    prior = None if nested is None else nested.activity_address(module)[0]
                    activities[id(module)] = (region_path(prior), _identifier(key))
        patches = []
        for module in self.root.modules():
            if id(module) in original_nodes:
                if original_nodes[id(module)] == self.bridge_region_id:
                    patches.append((module.__dict__, {COMPOSITE_ATTRIBUTE: self}))
                continue  # Never rewrite original native registries/domains.
            actual = tuple(module.modules())
            updates = {}
            for attribute, kind in ((REGISTRY_ATTRIBUTE, UltraTorchMatrixOwner),
                    (RECURRENCE_ATTRIBUTE, UltraSTDPSynapses), (CORTICAL_ATTRIBUTE, UltraCorticalControlOwner)):
                owners = tuple(value for value in actual if type(value) is kind)
                updates[attribute] = owners or None
            updates[DOMAIN_ATTRIBUTE] = updates[COMPOSITE_ATTRIBUTE] = self
            # Plain substrates are not registered torch modules. Only direct
            # actual memories belong to this subtree; preserved parent graph
            # roots remain separate, explicitly enumerated complete owners.
            from .ultra_substrate import UltraNeuralSubstrate
            memories = tuple({id(value): value for value in vars(module).values()
                if type(value) is UltraNeuralSubstrate}.values())
            updates[SUBSTRATE_ATTRIBUTE] = memories or None
            patches.append((module.__dict__, updates))
            key = module.__dict__.get("_ultra_native_activity_key")
            if key is not None:
                activities[id(module)] = (self.bridge_region_id, _identifier(key))
        actual_owners = tuple(value for value in self.root.modules()
            if type(value) in (UltraTorchMatrixOwner, UltraSTDPSynapses, UltraCorticalControlOwner))
        if any(id(owner) not in addresses for owner in actual_owners):
            raise ValueError("connected graph contains an unowned learned authority")
        if len(set((*addresses.values(), *activities.values()))) != len(addresses) + len(activities):
            raise ValueError("qualified learned/activity identities collide within a connected component")
        views = self._view_plan(addresses)
        view_guards = tuple((module, self._view_signature(module)) for module in self.root.modules() if id(module) in views)
        before = tuple((target, {key: (key in target, target.get(key)) for key in updates}) for target, updates in patches)
        try:
            for target, updates in patches:
                for key, value in updates.items():
                    if value is None: target.pop(key, None)
                    else: target[key] = value
        except BaseException:
            for target, values in before:
                for key, (present, value) in values.items():
                    if present: target[key] = value
                    else: target.pop(key, None)
            raise
        self._addresses, self._regions, self._activities, self._component_nodes, self._views = addresses, regions, activities, original_nodes, views
        self._view_guards = view_guards
        self._bound_revisions = tuple((id(domain), domain.mutation_revision) for domain in self.domains)

    @contextmanager
    def registry_read(self):
        with ExitStack() as scopes:
            for domain in self.domains: scopes.enter_context(domain.registry_read())
            with self._lock:
                if self._closed or self._phase not in (None, "construct"):
                    raise RuntimeError("connected registry is unavailable during its ownership transition")
                if self._retired:
                    raise RuntimeError("connected registry retains cleanup charges; retry its exact retirement owner")
                current = tuple((id(domain), domain.mutation_revision) for domain in self.domains)
                if current != self._bound_revisions:
                    # New registry metadata must be admitted by the topology
                    # coordinator before publication, never silently allocated
                    # while a learned/read callback owns an old closure.
                    raise RuntimeError("connected topology changed; refresh the qualified closure at its genuine quiescent boundary")
                if any(self._view_signature(module) != signature for module, signature in self._view_guards):
                    raise RuntimeError("connected endpoint topology changed outside its admitted qualified boundary")
                yield self

    def _current(self):
        with self.registry_read(): return self

    def _refresh_under_topology(self, receipts):
        """Trusted receipt capability from one actual all-domain topology gate."""
        for domain in self.domains:
            domain._execution_gate.validate_receipt(receipts.get(id(domain)), "topology")
        if tuple((id(domain), domain.mutation_revision) for domain in self.domains) == self._bound_revisions:
            return False
        with self._transition("topology-refresh"), self._admission_fences():
            if self._retired: raise RuntimeError("connected topology refresh awaits prior cleanup")
            size = 32768 + len(tuple(self.root.modules())) * 1024 + sum(len(value.result.owners) * 512 for value in self.components)
            lease = self.resources.acquire(size, "Ultra replacement qualified connected topology metadata")
            try:
                from .connected_regions import ConnectedOmniDecoder
                for module in tuple(self.root.modules()):
                    if type(module) is ConnectedOmniDecoder: module._refresh_views()
                self._rebuild()
            except BaseException:
                self._retired.append(lease); self._cleanup_committed = False
                self._cleanup()
                raise
            old, self._lease = self._lease, lease
            self._registry_revision += 1
            if old is not None: self._retired.append(old)
            self._cleanup_committed = True
            self._cleanup()
            return True

    def qualified_address(self, owner):
        value = self._addresses.get(id(owner))
        if value is None or value[1] != owner.owner_id:
            raise ValueError("connected owner has no exact original qualified identity")
        return value

    def region_address(self, region):
        value = self._regions.get(id(region))
        if value is None: raise ValueError("connected cortical region is outside its qualified lifetime")
        return value

    def activity_address(self, module):
        value = self._activities.get(id(module))
        if value is None or value[1] != module.__dict__.get("_ultra_native_activity_key"):
            raise ValueError("connected retained activity has no exact qualified identity")
        return value

    def _view_plan(self, addresses):
        from .connected_regions import ConnectedOmniDecoder, RegionExchange, NativeRegion
        from .ultra_connected_native import UltraExchangeEdge
        from .ultra_torch import UltraPackedLinear
        views, seen = {}, set()
        def exchange(module, kind, prefix, regions):
            if type(module) is not RegionExchange:
                raise ValueError("connected native exchange is not its exact original operator")
            edges = module.__dict__.get("_ultra_connected_edges")
            if (type(edges) is not tuple or len(edges) != len(regions) * (len(regions) - 1) or
                    tuple(module.widths) != tuple(region.config.d_model for region in regions) or
                    any(type(edge) is not UltraExchangeEdge for edge in edges) or
                    {id(edge.projection) for edge in edges} != {id(view) for view in module.bridges.values()}):
                raise ValueError("connected exchange lost its actual declared source/target projection bindings")
            pairs, records = set(), []
            for edge in edges:
                pair = edge.source, edge.target
                if (any(type(index) is not int or not 0 <= index < len(regions) for index in pair) or
                        edge.source == edge.target or pair in pairs or type(edge.projection) is not UltraPackedLinear):
                    raise ValueError("connected exchange has duplicate, foreign or invalid endpoint bindings")
                if (type(edge.slot_key) is not str or edge.slot_key != f"r{edge.source}_to_r{edge.target}" or
                        module.bridges._modules.get(edge.slot_key) is not edge.projection):
                    raise ValueError("connected exchange's actual executed slot differs from its declared endpoints")
                pairs.add(pair)
                owner = edge.projection.owner
                source, target = regions[edge.source], regions[edge.target]
                if ((owner.matrix.rows, owner.matrix.columns) != (target.config.d_model, source.config.d_model) or
                        owner.bias_matrix is not None or id(owner) not in addresses):
                    raise ValueError("connected exchange endpoints differ from their real packed projection")
                records.append({"sourceRegionPath": (*prefix, source.identity.region_id),
                    "targetRegionPath": (*prefix, target.identity.region_id),
                    "projectionSlot": edge.slot_key,
                    "projectionOwner": json.dumps(addresses[id(owner)], separators=(",", ":")),
                    "nativeOwnerId": owner.owner_id, "inputFeatures": owner.matrix.columns, "outputFeatures": owner.matrix.rows})
            views[id(module)] = {"type": "RegionExchange", "kind": kind, "regionPath": prefix,
                "widths": tuple(module.widths), "edges": tuple(records)}
        def decoder(module, prefix):
            if type(module) is not ConnectedOmniDecoder or id(module) in seen:
                raise ValueError("connected decoder topology is cyclic, shared or not its exact native view")
            seen.add(id(module))
            regions = tuple(module.regions)
            if any(type(region) is not NativeRegion for region in regions):
                raise ValueError("connected decoder contains a foreign regional operator")
            views[id(module)] = {"type": "ConnectedOmniDecoder", "regionPath": prefix,
                "regions": tuple({"regionPath": (*prefix, region.identity.region_id),
                    "parentId": region.identity.parent_id, "sourceGenerationSha256": region.identity.generation_sha256,
                    "dModel": region.config.d_model, "ideaDimensions": region.config.idea_dim,
                    "vsaDimensions": region.config.vsa_dim} for region in regions),
                "oneAutoregressiveSampler": True}
            exchange(module.workspace_exchange, "workspace", prefix, regions)
            exchange(module.cortical_exchange, "cortical", prefix, regions)
            exchange(module.action_argument_head.transition.exchange, "argument", prefix, regions)
            for region in regions:
                if type(region.decoder) is ConnectedOmniDecoder:
                    decoder(region.decoder, (*prefix, region.identity.region_id))
        decoder(self.root.decoder, ())
        return views

    @staticmethod
    def _view_signature(module):
        from .connected_regions import ConnectedOmniDecoder, RegionExchange
        if type(module) is ConnectedOmniDecoder:
            return (type(module), tuple(module.widths), tuple((id(region), region.identity, region.config.d_model,
                region.config.idea_dim, region.config.vsa_dim) for region in module.regions),
                id(module.workspace_exchange), id(module.cortical_exchange), id(module.action_argument_head.transition.exchange))
        if type(module) is RegionExchange:
            return (type(module), tuple(module.widths), tuple((key, id(value)) for key, value in module.bridges.items()),
                tuple((edge.source, edge.target, edge.slot_key, id(edge.projection)) for edge in module._ultra_connected_edges))
        raise ValueError("foreign connected topology view")

    def view_configuration(self, module):
        value = self._views.get(id(module))
        if value is None: raise ValueError("connected state view lacks its exact endpoint declaration")
        if not any(candidate is module and self._view_signature(module) == signature for candidate, signature in self._view_guards):
            raise ValueError("connected topology view changed outside its admitted exact source binding")
        return value

    def execution_binding(self):
        return tuple((domain, domain.execution_binding()) for domain in self.domains)

    def validate_execution_binding(self, binding):
        if type(binding) is not tuple or tuple(domain for domain, _value in binding) != self.domains:
            raise ValueError("connected execution binding has another actual component closure")
        for domain, value in binding: domain.validate_execution_binding(value)
        return binding

    @contextmanager
    def execution_read(self, kind="forward"):
        with ExitStack() as scopes:
            yield tuple(scopes.enter_context(domain.execution_read(kind=kind)) for domain in self.domains)

    @contextmanager
    def execution_write(self, kind="learning"):
        with ExitStack() as scopes:
            yield tuple(scopes.enter_context(domain.execution_write(kind=kind)) for domain in self.domains)

    @contextmanager
    def quiescent_growth(self, *, cancelled=None):
        """Real per-domain growth boundaries plus their exact active receipts."""
        with ExitStack() as scopes:
            receipts = {}
            for domain in self.domains:
                scopes.enter_context(domain.quiescent_growth(cancelled=cancelled))
                gate = domain._execution_gate
                # The trusted domain API owns this exact top-of-stack lease;
                # no caller bool or manufactured receipt grants admission.
                receipt = gate._writer_receipts[-1]
                gate.validate_receipt(receipt, "topology")
                receipts[id(domain)] = receipt
            yield receipts

    def descriptor(self):
        with self.registry_read():
            body = {"format": FORMAT, "version": VERSION, "bridgeRegionId": self.bridge_region_id,
                "components": [{"regionId": value.region_id, "parentIds": value.parent_ids,
                    "completeSha256": value.complete_sha256, "runtimeSha256": value.runtime_sha256,
                    "nativeOwnerIds": tuple(owner.owner_id for family in self._families(value) for owner in family),
                    "qualifiedOwnerAddresses": tuple(self.qualified_address(owner)
                        for family in self._families(value) for owner in family)}
                    for value in self.components]}
            return {**body, "sha256": _digest(body)}

    def _cleanup(self):
        while self._retired:
            try: self._retired[0].release()
            except BaseException as cause:
                from .ultra_temporal import UltraTemporalCleanupError
                error = UltraTemporalCleanupError(len(self._retired), committed=self._cleanup_committed)
                error.retirement_owner, error.operation = self, "connected-native-registry-retirement"
                raise error from cause
            self._retired.pop(0)

    def retry_cleanup(self):
        with self._lock:
            if self._phase is not None: raise RuntimeError("connected registry cleanup was recursively reentered")
            self._phase = "cleanup"
            try: self._cleanup()
            finally: self._phase = None

    def close(self):
        # Drain genuine activity before withdrawing the qualified authority.
        # A same-thread resource callback inside a learner/read cannot inherit
        # close permission from an RLock. Already committed cleanup needs no
        # component lease, because those lifetimes may now be closed as well.
        with ExitStack() as execution:
            if not self._closed:
                for domain in self.domains:
                    execution.enter_context(domain._execution_gate.exclusive("close"))
            with self._lock:
                if self._phase is not None: raise RuntimeError("connected registry cannot close during publication")
                self._phase = "close"
                try:
                    if not self._closed:
                        if self._lease is not None: self._retired.append(self._lease)
                        self._lease, self._closed = None, True
                        self._cleanup_committed = True
                    self._cleanup()
                finally: self._phase = None


def composite_domain(root):
    value = root.__dict__.get(COMPOSITE_ATTRIBUTE)
    if value is not None and (type(value) is not UltraCompositeDomain or value._closed):
        raise ValueError("native composite ownership metadata is malformed or closed")
    return value


def qualified_address(root, owner):
    domain = composite_domain(root)
    return ("", owner.owner_id) if domain is None else domain.qualified_address(owner)


def scope_for_roots(roots):
    """Resolve one explicit qualified forest, never infer one from owner names.

    Existing parent subtrees still retain their original single-domain metadata.
    At least one supplied root must therefore carry the assembled authority;
    every owner subsequently admitted is checked against that exact authority.
    """
    domains = {id(value): value for root in roots
        if (value := composite_domain(root)) is not None}
    if len(domains) > 1:
        raise ValueError("one logical operation cannot join unrelated connected authorities")
    return next(iter(domains.values()), None)


def stable_identity(scope, owner):
    return owner.owner_id if scope is None else scope.qualified_address(owner)


def encoded_identity(scope, owner):
    value = stable_identity(scope, owner)
    return value if scope is None else json.dumps(value, separators=(",", ":"))


__all__ = ["UltraConnectedComponent", "UltraCompositeDomain", "COMPOSITE_ATTRIBUTE", "composite_domain", "qualified_address",
    "scope_for_roots", "stable_identity", "encoded_identity"]
