"""Basic7 inspection from the actual one-domain, SAME-MSS Save source.

The existing catalog reader owns pins/fences, its actual Save frame, bounded
FD verification, callbacks and cleanup. This closed7 arm adds current nested
plain-memory/router graph DATA to that SAME sharder/index. It never creates a
model, a graph store, a Source/constructor grant or a floating learned cache.
"""
from __future__ import annotations

from contextlib import ExitStack
import inspect
import weakref

from . import basic_whole_brain_catalog as B


_KEY = object()
_SCOPES = weakref.WeakSet()


def basic_connected_source_binding(metadata):
    """Closed saved DATA only; the real publisher separately proves live7."""
    from .basic_connected_state import validate_basic_connected_domain_state
    from .full_merge import validate_connected_descriptor
    from .whole_brain_catalog import _sha
    record = validate_basic_connected_domain_state(metadata.get("basicNativeDomain"))
    state = metadata.get("mutable_state")
    config = metadata.get("config")
    descriptor = validate_connected_descriptor(metadata.get("connected_regions"))
    if (type(config) is not dict or config.get("native_architecture") != record["constructor"]
            or metadata.get("brain_id") != record["sourceId"] or metadata.get("basicLearning") != record["learningHead"]
            or metadata.get("substrate") != record["memory"] or metadata.get("connected_graph_states") is not None
            or descriptor["sha256"] != record["constructor"]["connectedDescriptorSha256"]
            or type(state) is not dict or state.get("format") != "omni-mutable-state" or type(state.get("formatVersion")) is not int
            or state["formatVersion"] != 1 or not _sha(state.get("activeGeneration"))
            or state.get("contentSha256") != state["activeGeneration"]
            or state.get("generationManifest") != "generations/" + state["activeGeneration"] + "/manifest.json"
            or not _sha(state.get("generationManifestSha256"))):
        raise ValueError("Basic7 catalog lost its exact current Root/descriptor/head/bank/MSS binding")
    return B.validate_basic_catalog_binding({"format": B.BINDING_FORMAT, "version": 1,
        "sourceId": record["sourceId"], "stateGeneration": state["activeGeneration"],
        "domainSha256": B.basic_catalog_data_digest(record)})


class _ConnectedCatalogRead(B._BasicCatalogRead):
    def __init__(self, key, brain, domain, metadata, registry, frame):
        if key is not _KEY: raise TypeError("Basic7 catalog has no caller/JSON reader issuer")
        super().__init__(B._KEY, brain, domain, metadata, registry, frame)
        self.memories, self.routers, self.contexts = (), (), {}
        _SCOPES.add(self)

    def prepare(self):
        from .basic_packed_owner import _Fence, _tensor_binding
        from .basic_native_factory import basic_brain_binding
        from .basic_connected_plan import require_basic_connected_forest
        from .basic_connected_state import validate_basic_connected_domain_state, basic_connected_domain_state_record
        from .basic_connected_memory import basic_connected_memory_roots
        from .basic_substrate import basic_substrate_module_root
        from .basic_router import router_views, require_basic_router_view
        from .whole_brain_catalog import _address, _region_identity
        self._identity(); self.domain.require_brain_coverage()
        basic_connected_source_binding(self.metadata)
        self.owners = self.domain._inventory()
        self.state_record = validate_basic_connected_domain_state(self.metadata["basicNativeDomain"])
        self.state_digest = B.basic_catalog_data_digest(self.state_record)
        if B.basic_catalog_data_digest(basic_connected_domain_state_record(self.domain)) != self.state_digest:
            raise ValueError("Basic7 catalog refuses a different current one-domain source")
        brain, plan = basic_brain_binding(self.domain)
        roots = require_basic_connected_forest(self.domain)
        if brain is not self.brain or plan.descriptor != self.state_record["constructor"] or tuple(roots) != B._ROLES:
            raise TypeError("Basic7 catalog lost its actual retained/new-bridge forest")
        self.memories = basic_connected_memory_roots(self.domain)
        if len(self.memories) != 1 + len(self.state_record["regionalMemories"]):
            raise ValueError("Basic7 catalog omitted an actual root/nested plain memory")
        memory = dict(self.memories).get("memory")
        if memory is not brain.memory: raise ValueError("Basic7 catalog substituted its actual root plain memory")
        self.roots = dict(roots, memory=basic_substrate_module_root(memory))
        self.root_bindings = tuple(self.roots.items())
        self.routers = tuple((view, require_basic_router_view(view)) for view in router_views(self.domain))
        decoder_region = _address("region", brain.brain_id, ["registered-role", "decoder"])
        pending = [(brain.decoder, "decoder", decoder_region, ())]
        while pending:
            decoder, prefix, parent, native_path = pending.pop()
            for index, region in enumerate(decoder.regions):
                alias = prefix + ".regions." + str(index)
                if self.domain._nodes.get(alias) is not region:
                    raise ValueError("Basic7 catalog found an unregistered retained region")
                identity = _region_identity(region, parent, brain.brain_id, native_path)
                if identity is None: raise ValueError("Basic7 catalog retained region lacks its actual original lineage")
                self.contexts[alias] = identity
                from .connected_regions import ConnectedOmniDecoder
                if type(region.decoder) is ConnectedOmniDecoder:
                    pending.append((region.decoder, alias + ".decoder", identity["id"], tuple(identity["nativeRegionPath"])))
        with self.domain.pager._lock, ExitStack() as locks:
            for _name, owner in self.owners: locks.enter_context(owner._claim_lock)
            for name, owner in self.owners:
                if self.snapshot is None:
                    if (owner._phase != "idle" or owner._active_source is not None or owner._active_update is not None
                            or owner._load_source is not None or owner._closing_call):
                        raise RuntimeError("Basic7 catalog cannot replace an actual live canonical source")
                    owner._basic_catalog_read, owner._phase = self, "basic-catalog"
                    self.claims.append(owner)
                self.pins.append(self.domain.pager.pin_cpu_source(owner, expected_name=name, expected_policy=brain.resource_policy))
        tensors = tuple(value for _name, owner in self.owners for _key, value in owner._canonical())
        values = tuple(value for role in ("core", "plasticity") for value in self.registry[role].values())
        self.fence = _Fence(tensors + values); self.fence.enter()
        self.seals = tuple((owner, owner._canonical_state, owner._digests()) for _name, owner in self.owners)
        self.bindings = tuple((value, _tensor_binding(value)) for value in values)
        self.prepared = True
        self.require()

    def require(self):
        super().require()
        from .basic_connected_memory import basic_connected_memory_roots
        from .basic_router import router_views, require_basic_router_view
        if (tuple((path, id(memory)) for path, memory in basic_connected_memory_roots(self.domain)) !=
                tuple((path, id(memory)) for path, memory in self.memories)
                or tuple((view, require_basic_router_view(view)) for view in router_views(self.domain)) != self.routers):
            raise ValueError("Basic7 catalog changed its actual all-memory/router inventory")
        return self

    def close(self):
        super().close()
        if self.closed: self.memories, self.routers, self.contexts = (), (), {}


def require_basic_connected_catalog_read(value, brain, metadata):
    if (type(value) is not _ConnectedCatalogRead or value not in _SCOPES or value.brain is not brain
            or value.metadata is not metadata):
        raise TypeError("Basic7 catalog needs its actual privately issued Save reader")
    return value.require()


def publish_basic_connected_catalog(brain, metadata, engine_path, *, admit, reserve_disk, cancelled=None, tensor_registry=None):
    from .basic_learning import basic_domain_for_brain
    from .whole_brain_catalog import publish_whole_brain_catalog
    domain = basic_domain_for_brain(brain)
    if domain is None or type(tensor_registry) is not dict or set(tensor_registry) != {"core", "plasticity"}:
        raise TypeError("Basic7 catalog needs the actual one-domain/SAME-MSS role registries")
    frame = inspect.currentframe().f_back
    if frame.f_code is B.publish_basic_whole_brain_catalog.__code__: frame = frame.f_back
    if frame.f_code is publish_whole_brain_catalog.__code__: frame = frame.f_back
    prior = brain.__dict__.get(B._FIELD)
    if prior is not None:
        if type(prior) is not _ConnectedCatalogRead or prior not in _SCOPES or prior.brain is not brain:
            raise TypeError("Basic7 catalog retains another original reader's cleanup")
        prior.close()
    scope = _ConnectedCatalogRead(_KEY, brain, domain, metadata, tensor_registry, frame)
    try:
        scope.prepare()
        guarded_admit = lambda size, label: scope.callback(admit, size, label)
        guarded_cancel = None if cancelled is None else lambda: scope.callback(cancelled)
        scope.verify_saved_generation(guarded_admit, guarded_cancel)
        return publish_whole_brain_catalog(brain, metadata, engine_path,
            admit=guarded_admit, reserve_disk=lambda size, label: scope.callback(reserve_disk, size, label),
            cancelled=guarded_cancel, tensor_registry=tensor_registry, _basic_scope=scope)
    except BaseException as error:
        error.retirement_owner = scope
        raise
    finally: scope.close()


def _level(owner, offset):
    """One exact flat128 trit from this Scope's already pinned real owner."""
    from .basic_ternary_codec import _group_rank
    from .basic_ternary_layout import group_bit_span
    if type(offset) is not int or not 0 <= offset < owner.layout.weights.count:
        raise ValueError("Basic catalog contact escaped its actual allocated canonical owner")
    span = group_bit_span(owner.layout.weights, offset // 128)
    rank = _group_rank(owner._read_bytes(owner._basic_codes, span.byte_start, span.byte_count), span)
    return (rank // (3 ** (offset % 128))) % 3 - 1


def emit_basic_connected_records(scope, brain, metadata, append, counts, database):
    """Only the real generic emitter's existing append/index continuation."""
    require_basic_connected_catalog_read(scope, brain, metadata)
    from .whole_brain_catalog import publish_whole_brain_catalog, _address
    frame = inspect.currentframe()
    admit = None
    try:
        caller = None if frame is None else frame.f_back
        if caller is not None and caller.f_code is B.emit_basic_catalog_records.__code__: caller = caller.f_back
        if (caller is None or caller.f_code is not publish_whole_brain_catalog.__code__
                or caller.f_locals.get("_basic_scope") is not scope or caller.f_locals.get("append") is not append
                or caller.f_locals.get("counts") is not counts or caller.f_locals.get("database") is not database
                or caller.f_locals.get("metadata") is not metadata):
            raise TypeError("Basic7 graph records have no actual Save sharder/index continuation")
        admit = caller.f_locals["admit"]
    finally: del frame
    source = {"sourceKind": "basic-unified-mss", "sourceGeneration": scope.pointer["activeGeneration"]}
    def emit(row):
        from .root_metadata_publication import _bound
        # Real node labels/provenance may be larger than a module header.
        # Admit their exact existing DATA bound BEFORE JSON encoding/copy.
        admit(512 * 1024 + 8 * _bound(row), "Basic actual graph record/provenance")
        append(row)
        name = {"region": "regions", "owner": "owners", "alias": "aliases", "membership": "memberships",
            "bridge": "bridges", "inspection": "inspections"}[row["kind"]]
        counts[name] += 1
    def actual_owner(module):
        row = database.execute("SELECT alias FROM owners WHERE object_key=?", (str(id(module)),)).fetchone()
        if row is None: raise ValueError("Basic7 graph storage has no actual registered canonical owner")
        return _address("owner", brain.brain_id, row[0])
    def parent(path, root_role):
        if path == root_role:
            return _address("region", brain.brain_id, ["registered-role", root_role]), (), {"brainId": brain.brain_id}
        context = scope.contexts.get(path.rsplit(".", 1)[0])
        if context is None: raise ValueError("Basic7 graph scope lost an actual retained regional lineage")
        return context["id"], tuple(context["nativeRegionPath"]), context["lineage"]
    def node(alias, class_name, region, *, original=None, **extra):
        identifier = _address("owner", brain.brain_id, alias)
        emit({"kind": "owner", "id": identifier, "canonicalAlias": alias, "className": class_name,
            "packedFields": [], "canonicalAllocation": False, "evidence": "actual-registered-object", **source,
            **({"originalId": original} if original is not None else {}), **extra})
        emit({"kind": "alias", "id": _address("alias", brain.brain_id, alias), "alias": alias, "ownerId": identifier,
            "evidence": "same-actual-registered-object"})
        emit({"kind": "membership", "id": _address("membership", brain.brain_id, [region, alias]),
            "regionId": region, "ownerId": identifier, "evidence": "actual-registered-containment-not-semantic-neuron-overlap"})
        return identifier
    def contact(identifier, left, right, owner, exchange, *, plain, **extra):
        emit({"kind": "bridge", "id": _address("bridge", brain.brain_id, identifier),
            "sourceRegionId": left, "targetRegionId": right, "ownerId": owner, "endpointKind": "owner",
            "exchange": exchange, "evidence": "actual-basic-plain-contact", "plainTrit": plain,
            "learnedNonzeroObserved": False, "firingObserved": False, **source, **extra})
    for path, memory in scope.memories:
        scope.require()
        from .basic_substrate import require_basic_substrate
        require_basic_substrate(memory, scope.domain); memory._require_sealed_metadata()
        parent_id, native_path, lineage = parent(path, "memory")
        region_id = _address("region", brain.brain_id, ["basic-memory", path])
        emit({"kind": "region", "id": region_id, "parentRegionId": parent_id, "label": path,
            "regionKind": "basic-memory", "lineage": lineage, "nativeRegionPath": list(native_path),
            "modulePath": path, "evidence": "actual-basic-memory-structure", **source})
        from .basic_connected_memory import require_basic_connected_memory_binding
        from .basic_connected_memory import _PREFIXES
        from .basic_substrate import _CONNECTED_BINDINGS
        binding = require_basic_connected_memory_binding(_CONNECTED_BINDINGS.get(memory), memory)
        if memory._metadata_tensor is not None:
            key = binding.structure_key
            if scope.registry["plasticity"].get(key) is not memory._metadata_tensor:
                raise ValueError("Basic7 memory topology is not its actual SAME saved MSS tensor")
            emit({"kind": "inspection", "id": _address("inspection", brain.brain_id, ["plasticity", key]),
                "ownerId": actual_owner(memory._module_root), "role": "plasticity", "moduleId": key, "tensorKey": key,
                "field": "basic-memory-structure", "memoryModulePath": path,
                "evidence": "actual-save-role-and-registered-buffer-key", **source})
        def neuron_id(identifier): return _address("owner", brain.brain_id, path + "/neurons/" + identifier)
        for identifier, record in memory.neurons.items():
            if type(record) is not dict or record.get("id") != identifier:
                raise ValueError("Basic7 memory catalog lost an original actual neuron identity")
            owner, start = memory.neuron_vectors._address(identifier)
            node(path + "/neurons/" + identifier, "BasicMemoryNeuron", region_id, original=identifier,
                memoryModulePath=path, storageOwnerId=actual_owner(owner), logicalStart=start,
                logicalCount=memory.space.dimensions, structureKey=binding.structure_key,
                originalNamespace=_PREFIXES[binding], originalMetadata=record)
        for assembly in memory.assemblies:
            identifier = assembly["id"]
            if identifier not in memory.neurons or identifier not in memory.assembly_vectors._members:
                raise ValueError("Basic7 assembly has no actual shared plain neuron/vector row")
            alias = path + "/assemblies/" + identifier
            emit({"kind": "alias", "id": _address("alias", brain.brain_id, alias), "alias": alias,
                "ownerId": neuron_id(identifier), "originalId": identifier, "memoryModulePath": path,
                "evidence": "same-actual-registered-object"})
            for kind, field in (("neuron", "neuron_ids"), ("assembly", "child_assembly_ids")):
                for ordinal, member in enumerate(assembly.get(field, ())):
                    if member not in memory.neurons or kind == "assembly" and member not in memory.assembly_vectors._members:
                        raise ValueError("Basic7 assembly composition has an absent actual endpoint")
                    emit({"kind": "membership", "id": _address("membership", brain.brain_id,
                        [path, identifier, kind, ordinal, member]), "regionId": neuron_id(identifier), "ownerId": neuron_id(member),
                        "structuralRelation": "assembly-" + kind, "memoryModulePath": path,
                        "evidence": "actual-registered-containment-not-semantic-neuron-overlap"})
        for identifier, record in memory.synapses._records.items():
            data = record.metadata
            if data.get("id") != identifier or data["source_id"] not in memory.neurons or data["target_id"] not in memory.neurons:
                raise ValueError("Basic7 declared plain contact lost its actual original endpoints")
            owner, offset = memory.synapses._address(record.lane)
            contact(["basic-memory-contact", path, identifier], neuron_id(data["source_id"]), neuron_id(data["target_id"]),
                actual_owner(owner), "basic-memory-contact", plain=_level(owner, offset), originalId=identifier,
                memoryModulePath=path, structureKey=binding.structure_key, logicalStart=offset, logicalCount=1)
    from .basic_router_layout import router_block_address
    for _view, origin in scope.routers:
        scope.require()
        path, count = origin.declaration.module_name, origin.declaration.neurons
        parent_id, native_path, lineage = parent(path, "router")
        region_id = _address("region", brain.brain_id, ["basic-router", path])
        emit({"kind": "region", "id": region_id, "parentRegionId": parent_id, "label": path,
            "regionKind": "basic-router", "lineage": lineage, "nativeRegionPath": list(native_path),
            "modulePath": path, "evidence": "actual-basic-router-population", **source})
        def router_neuron(index): return _address("owner", brain.brain_id, path + "/neurons/" + str(index))
        storage_owners = [actual_owner(origin.input_owner), actual_owner(origin.output_owner)]
        for index in range(count):
            node(path + "/neurons/" + str(index), "BasicSpikingNeuron", region_id, neuronIndex=index,
                routerModulePath=path, storageOwnerId=storage_owners[0], storageOwnerIds=storage_owners)
        for key, owner in origin.topology.ordered():
            _r, _c, r0, c0, rows, columns = router_block_address(origin.declaration, key)
            storage = actual_owner(owner)
            for row in range(rows):
                for column in range(columns):
                    offset = row * 64 + column
                    trit = _level(owner, offset)
                    if trit == 0: continue  # Canonical allocated zero slots are already exact owner/inspection DATA, not live edges.
                    contact(["basic-router-contact", path, key, offset], router_neuron(c0 + column), router_neuron(r0 + row),
                        storage, "basic-router-contact", plain=trit, routerModulePath=path,
                        sourceNeuron=c0 + column, targetNeuron=r0 + row, logicalStart=offset, logicalCount=1)
    scope.require()


__all__ = ["basic_connected_source_binding", "publish_basic_connected_catalog",
    "require_basic_connected_catalog_read", "emit_basic_connected_records"]
